"""Single inference entry point (spec 3.7): raw image file -> probability, label and confidence.

Preprocessing is `src.data.make_dataset`, the same function used for training, validation and test,
so it is written once (spec 6.1: no duplicated preprocessing). Run from the repository root:
    python -m src.predict path/to/xray.jpeg [more.jpeg ...]
"""
import argparse
import json
import os
import time

import pandas as pd

from .data import make_dataset
from .models import assert_deterministic, build_vgg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(ROOT, "models", "vgg16_inference.weights.h5")
THRESHOLD = 0.15   # fixed on the validation set (notebook 4a, section 8); never tuned on the test set


def load_model(weights: str = DEFAULT_WEIGHTS):
    """Rebuild VGG16 + head without downloading ImageNet weights, then load the trained weights."""
    if not os.path.exists(weights):
        raise FileNotFoundError(f"Trained weights not found: {weights}. Run notebook "
                                "AIE231_M5a_Inference_pipeline and put vgg16_inference.weights.h5 in models/.")
    model, _ = build_vgg(0.5, pretrained=False)
    model.load_weights(weights)
    assert_deterministic(model)          # fails if Dropout were active at inference
    return model


def predict(path, model, threshold: float = THRESHOLD) -> dict:
    """Probability of PNEUMONIA for one image file, with the decision at `threshold`."""
    ds = make_dataset(pd.DataFrame({"path": [str(path)], "label": [0]}), batch_size=1)
    t0 = time.perf_counter()
    p = float(model.predict(ds, verbose=0).ravel()[0])
    ms = (time.perf_counter() - t0) * 1000
    label = "PNEUMONIA" if p >= threshold else "NORMAL"
    return dict(file=os.path.basename(str(path)), p_pneumonia=round(p, 4), label=label,
                confidence=round(p if label == "PNEUMONIA" else 1 - p, 4), threshold=threshold,
                ms=round(ms, 1), note="Course project, not a diagnostic tool.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    a = ap.parse_args()
    model = load_model(a.weights)
    for img in a.images:
        print(json.dumps(predict(img, model, a.threshold)))


if __name__ == "__main__":
    main()