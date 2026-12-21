"""Training entry point (spec 3.4, 3.5, 6.1): data preparation, training loops, callbacks and logging.

Trains the final recipe (configs/final_recipe.json) for each seed, logs every run to
experiments/experiment_log.csv and saves the weights to models/. Needs a GPU for reasonable
speed (about 8-14 minutes per seed on a Colab T4). Run from the repository root:

    python -m src.train --author "Your Name"                         # final recipe, seeds from the config
    python -m src.train --seeds 42 --author "Your Name"              # one seed
    python -m src.train --author "Your Name" --predict-test          # also predict the test set ONCE (reproduction)
    python -m src.evaluate --frozen experiments/reproduced_test_predictions.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from .data import (SEED, build_inventory, check_no_leakage, class_weights, download,
                   drop_exact_duplicates, find_data_root, make_dataset, make_splits, rebase_paths)
from .explog import log_run
from .metrics import binary_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "configs", "final_recipe.json")
LOG = os.path.join(ROOT, "experiments", "experiment_log.csv")
MODELS = os.path.join(ROOT, "models")


def prepare_splits(inventory_csv: str = None) -> pd.DataFrame:
    """Download the data, build (or reload) the inventory, drop duplicates and make the leak-free 70/15/15 split.

    Hashing every image takes minutes, so the inventory is cached in `inventory_csv` when given.
    """
    root = find_data_root(download())
    if inventory_csv and os.path.exists(inventory_csv):
        inv = rebase_paths(pd.read_csv(inventory_csv), root)
    else:
        inv = build_inventory(root)
        if inventory_csv:
            os.makedirs(os.path.dirname(inventory_csv) or ".", exist_ok=True)
            inv.to_csv(inventory_csv, index=False)
    df = make_splits(drop_exact_duplicates(inv))
    check_no_leakage(df)
    return df


def train_pipeline(train_df: pd.DataFrame, batch_size: int = 32, augment: bool = True, seed: int = SEED):
    """Training tf.data pipeline: decode once into a RAM cache, reshuffle every epoch, augment after the cache.

    Same decoding as `make_dataset` (one preprocessing path for training and inference); the augmentation
    (rotation 0.04, zoom 0.1, contrast 0.15, no flips) runs on the training set only.
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    raw = make_dataset(train_df, batch_size, training=True, seed=seed).unbatch().cache()
    ds = raw.shuffle(len(train_df), seed=seed, reshuffle_each_iteration=True).batch(batch_size)
    if augment:
        aug = tf.keras.Sequential([layers.RandomRotation(0.04, seed=seed), layers.RandomZoom(0.1, seed=seed),
                                   layers.RandomContrast(0.15, seed=seed)])
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def gradient_tape_step(model, optimizer, x, y, class_weight: dict = None) -> float:
    """One manual training step (spec 3.4): forward pass, class-weighted BCE loss, gradients, update. Returns the loss."""
    import tensorflow as tf

    bce = tf.keras.losses.BinaryCrossentropy(reduction="none")
    y = tf.reshape(tf.cast(y, tf.float32), (-1, 1))
    with tf.GradientTape() as tape:
        p = model(x, training=True)
        loss = bce(y, p)
        if class_weight:
            loss = loss * tf.where(y[:, 0] > 0.5, class_weight[1], class_weight[0])
        loss = tf.reduce_mean(loss)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return float(loss)


def early_stopping(patience: int):
    """Early stopping on validation loss that restores the best weights (spec 3.4 regularization)."""
    from tensorflow import keras
    return keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)


def train_vgg_finetune(train_ds, val_ds, cw: dict, recipe: dict, seed: int):
    """Final recipe (Model C): ImageNet VGG16, head-only epochs, then block5 fine-tuning with early stopping.

    Returns (model, history dict of the fine-tuning stage).
    """
    import tensorflow as tf
    from tensorflow import keras

    from .models import build_vgg, unfreeze_last_block

    tf.keras.utils.set_random_seed(seed)
    model, base = build_vgg(recipe["dropout"], pretrained=True)
    cw = cw if recipe.get("class_weights", True) else None
    model.compile(keras.optimizers.Adam(recipe["head_lr"]), "binary_crossentropy")
    model.fit(train_ds, validation_data=val_ds, epochs=recipe["head_epochs"], class_weight=cw, verbose=2)
    unfreeze_last_block(model, base)                    # asserts 7,079,937 trainable weights
    model.compile(keras.optimizers.Adam(recipe["ft_lr"]), "binary_crossentropy")
    h = model.fit(train_ds, validation_data=val_ds, epochs=recipe["ft_epochs"], class_weight=cw, verbose=2,
                  callbacks=[early_stopping(patience=2)])
    return model, h.history


def save_inference_weights(model, dropout: float, path: str) -> str:
    """Save only the model weights (58.9 MB), without the optimizer state a compiled model would add (~110 MB)."""
    from .models import build_vgg
    clean, _ = build_vgg(dropout, pretrained=False)
    clean.set_weights(model.get_weights())
    clean.save_weights(path)
    return path


def run(config: str = CONFIG, seeds=None, author: str = "team", predict_test: bool = False,
        inventory_csv: str = None) -> pd.DataFrame:
    """Train the recipe in `config` for every seed, log each run, save weights; optionally predict the test set once."""
    from tensorflow import keras

    recipe = json.load(open(config))
    seeds = list(seeds or recipe["seeds"])
    df = prepare_splits(inventory_csv)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    cw = class_weights(tr)
    train_ds = train_pipeline(tr, 32, augment=bool(recipe.get("augmentation")))
    val_ds = make_dataset(va, 32).cache()
    test_ds = make_dataset(te, 32) if predict_test else None
    os.makedirs(MODELS, exist_ok=True)
    preds = te[["label", "subtype"]].assign(file=te.path.map(os.path.basename)).reset_index(drop=True)
    for seed in seeds:
        t0 = time.time()
        model, hist = train_vgg_finetune(train_ds, val_ds, cw, recipe, seed)
        secs = time.time() - t0
        p_val = model.predict(val_ds, verbose=0).ravel()
        m = binary_metrics(va.label.values, p_val, recipe["threshold"])
        bi = int(np.argmin(hist["val_loss"]))
        log_run(LOG, author, recipe["model"], dict(recipe, seeds=None), seed, secs, model.count_params(), "val",
                dict(m, train_loss=hist["loss"][bi], val_loss=hist["val_loss"][bi]),
                notes=f"src.train; threshold {recipe['threshold']}")
        save_inference_weights(model, recipe["dropout"], os.path.join(MODELS, f"vgg16_seed{seed}.weights.h5"))
        print(f"seed {seed}: val recall pneumonia {m['recall_pneumonia']:.3f}, recall normal {m['recall_normal']:.3f}, "
              f"AUC {m['auc']:.3f}, {secs / 60:.1f} min")
        if predict_test:
            preds[f"p{seed}"] = np.round(model.predict(test_ds, verbose=0).ravel(), 4)
        keras.backend.clear_session()
    if predict_test:
        out = os.path.join(ROOT, "experiments", "reproduced_test_predictions.csv")
        preds.to_csv(out, index=False)
        print("test predictions (reproduction, not the frozen results) ->", out)
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--seeds", type=int, nargs="*", help="default: the seeds in the config")
    ap.add_argument("--author", default="team", help="your name, written in the experiment log (spec 3.5)")
    ap.add_argument("--predict-test", action="store_true", help="predict the test set once after training")
    ap.add_argument("--inventory", default=os.path.join(ROOT, "experiments", "inventory.csv"),
                    help="cache of the image inventory (hashing every image takes minutes)")
    a = ap.parse_args()
    run(a.config, a.seeds, a.author, a.predict_test, a.inventory)


if __name__ == "__main__":
    main()
