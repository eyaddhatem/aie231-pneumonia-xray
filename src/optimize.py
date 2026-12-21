"""Bonus B1: model-size and speed optimization with measured results (spec 7, bonus).

Converts the trained Keras model to TensorFlow Lite four ways and measures, on the VALIDATION set only:
size on disk, CPU latency per image (batch 1, median of timed calls after a warm-up), AUC and recall at
the fixed threshold, and the share of decisions identical to the Keras model.

* float32       conversion only (checks that the conversion keeps the numbers)
* dynamic_int8  weights stored as 8-bit, activations float
* float16       weights stored as 16-bit floats
* full_int8     weights and activations 8-bit, calibrated on 100 TRAINING images

Decision rule, written before the run: keep the smallest variant with >= 99 % identical decisions and
no more than 0.005 lost recall on pneumonia. Run from the repository root (downloads the dataset):

    python -m src.optimize                         # all validation images
    python -m src.optimize --max-val 300           # quicker
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from .data import IMG_SIZE, SEED, make_dataset
from .metrics import binary_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = ("float32", "dynamic_int8", "float16", "full_int8")


def export_saved_model(model, path: str) -> str:
    """Export a Keras model as a TensorFlow SavedModel (the input of the TFLite converter)."""
    import tensorflow as tf
    try:
        model.export(path)                       # Keras 3
    except Exception:
        tf.saved_model.save(model, path)
    return path


def convert(saved_model: str, kind: str, out_path: str, calib_df: pd.DataFrame = None) -> str:
    """Convert a SavedModel to TFLite with one of KINDS and write it to `out_path`."""
    import tensorflow as tf

    c = tf.lite.TFLiteConverter.from_saved_model(saved_model)
    if kind in ("dynamic_int8", "float16", "full_int8"):
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    if kind == "float16":
        c.target_spec.supported_types = [tf.float16]
    if kind == "full_int8":
        if calib_df is None:
            raise ValueError("full_int8 needs calibration images (training set only)")

        def representative():
            for x, _ in make_dataset(calib_df, 1):
                yield [x]
        c.representative_dataset = representative
    with open(out_path, "wb") as f:
        f.write(c.convert())
    return out_path


def _interpreter(path: str):
    try:
        from ai_edge_litert.interpreter import Interpreter      # TF >= 2.20 moves the interpreter to LiteRT
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=path, num_threads=2)


def run_tflite(path: str, X: np.ndarray, timed: int = 30):
    """Probabilities for every image in X (batch 1) and the median latency in ms of calls 1..timed (call 0 warms up)."""
    it = _interpreter(path)
    inp = it.get_input_details()[0]
    it.resize_tensor_input(inp["index"], [1, IMG_SIZE, IMG_SIZE, 3])
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    probs, ts = np.empty(len(X), dtype=np.float32), []
    for i, x in enumerate(X):
        t0 = time.perf_counter()
        it.set_tensor(inp["index"], x[None].astype(inp["dtype"]))
        it.invoke()
        probs[i] = float(it.get_tensor(out["index"]).ravel()[0])
        if 0 < i <= timed:
            ts.append(time.perf_counter() - t0)
    return probs, 1000 * float(np.median(ts)) if ts else float("nan")


def run_keras(model, X: np.ndarray, timed: int = 30):
    """Keras reference on CPU: probabilities (batched) and median latency in ms of single-image calls."""
    import tensorflow as tf
    with tf.device("/CPU:0"):
        probs = model.predict(X, batch_size=32, verbose=0).ravel()
        ts = []
        for i in range(1, min(timed, len(X) - 1) + 1):
            t0 = time.perf_counter()
            model(X[i:i + 1], training=False)
            ts.append(time.perf_counter() - t0)
    return probs, 1000 * float(np.median(ts)) if ts else float("nan")


def compare(model, weights_path: str, val_x: np.ndarray, val_y: np.ndarray, calib_df: pd.DataFrame,
            out_dir: str, threshold: float = 0.15, kinds=KINDS) -> pd.DataFrame:
    """Convert, run and measure every variant against the Keras reference. Returns one row per variant."""
    os.makedirs(out_dir, exist_ok=True)
    saved = export_saved_model(model, os.path.join(out_dir, "vgg16_savedmodel"))
    p_ref, ms_ref = run_keras(model, val_x)
    rows = [dict(variant="Keras .weights.h5 (reference)", size_mb=os.path.getsize(weights_path) / 1e6,
                 cpu_ms=ms_ref, probs=p_ref)]
    for kind in kinds:
        try:
            path = convert(saved, kind, os.path.join(out_dir, f"vgg16_{kind}.tflite"), calib_df)
        except Exception as e:                       # a failed conversion is reported, not hidden
            print("conversion failed for", kind, repr(e)[:160])
            continue
        p, ms = run_tflite(path, val_x)
        rows.append(dict(variant="TFLite " + kind, size_mb=os.path.getsize(path) / 1e6, cpu_ms=ms, probs=p))
    table = []
    for r in rows:
        m = binary_metrics(val_y, r["probs"], threshold)
        table.append(dict(variant=r["variant"], size_mb=round(r["size_mb"], 1),
                          smaller_x=round(rows[0]["size_mb"] / r["size_mb"], 2), cpu_ms_per_image=round(r["cpu_ms"], 1),
                          auc=round(m["auc"], 4), recall_pneumonia=round(m["recall_pneumonia"], 4),
                          recall_normal=round(m["recall_normal"], 4), fn=m["fn"], fp=m["fp"],
                          same_decision_pct=round(100 * np.mean((r["probs"] >= threshold) == (p_ref >= threshold)), 2),
                          max_abs_dp=round(float(np.max(np.abs(r["probs"] - p_ref))), 4)))
    return pd.DataFrame(table)


def pick(table: pd.DataFrame, min_same: float = 99.0, max_recall_loss: float = 0.005):
    """The decision rule: smallest converted variant that keeps the decisions and the recall; None if none does."""
    ref = table.iloc[0]
    ok = table.iloc[1:]
    ok = ok[(ok.same_decision_pct >= min_same) & (ok.recall_pneumonia >= ref.recall_pneumonia - max_recall_loss)]
    return None if ok.empty else ok.sort_values("size_mb").iloc[0]


def main():
    from .predict import DEFAULT_WEIGHTS, THRESHOLD, load_model
    from .train import prepare_splits

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--max-val", type=int, default=None, help="use a stratified random subset of N validation images")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "optimized"))
    ap.add_argument("--inventory", default=os.path.join(ROOT, "experiments", "inventory.csv"))
    a = ap.parse_args()
    model = load_model(a.weights)
    df = prepare_splits(a.inventory)
    va, tr = df[df.split == "val"], df[df.split == "train"]
    if a.max_val and a.max_val < len(va):       # a stratified random subset: the split is sorted by class
        va = va.groupby("label", group_keys=False).apply(
            lambda g: g.sample(round(a.max_val * len(g) / len(va)), random_state=SEED))
    val_x = np.concatenate([x.numpy() for x, _ in make_dataset(va, 32)])
    table = compare(model, a.weights, val_x, va.label.to_numpy().astype(int), tr.sample(100, random_state=SEED),
                    a.out, THRESHOLD)
    out_csv = os.path.join(ROOT, "experiments", "bonus_size_speed.csv")
    table.to_csv(out_csv, index=False)
    print(table.to_string(index=False))
    best = pick(table)
    print("\nChosen:", "none kept the decisions (report this as the finding)" if best is None else
          f"{best.variant}, {best.size_mb} MB ({best.smaller_x}x smaller), {best.cpu_ms_per_image} ms per image on CPU")
    print("Validation set only, CPU, batch size 1. ->", out_csv)


if __name__ == "__main__":
    main()
