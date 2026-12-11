"""Single entry point for inference (spec 3.7): raw image file in, probability and decision out.

Usage (from the repository root):
    python -m src.predict path/to/xray.jpeg [--weights models/vgg16_inference.weights.h5] [--threshold 0.15]

The preprocessing is the training function `src.data.make_dataset` (resize to 224x224, 3 channels, pixels in [0, 255]);
the model rescales inside itself, so there is no separate scaler to save. This is a course project, not a diagnostic tool.
"""
import argparse
import json
import os

import pandas as pd

from src.data import make_dataset
from src.models import build_vgg

THRESHOLD = 0.15   # operating threshold fixed on validation (see experiments/README.md)
DEFAULT_WEIGHTS = os.path.join("models", "vgg16_inference.weights.h5")


def load_model(weights: str = DEFAULT_WEIGHTS):
    model, _ = build_vgg(0.5, pretrained=False)      # architecture only; the weights come from the file
    model.load_weights(weights)
    return model


def predict_image(path: str, model=None, threshold: float = THRESHOLD) -> dict:
    """Probability of pneumonia and the decision for one image file."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    model = model or load_model()
    batch = make_dataset(pd.DataFrame({"path": [path], "label": [0]}), 1)
    p = float(model.predict(batch, verbose=0).ravel()[0])
    return {"file": os.path.basename(path), "p_pneumonia": round(p, 4), "threshold": threshold,
            "decision": "PNEUMONIA" if p >= threshold else "NORMAL"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    a = ap.parse_args()
    print(json.dumps(predict_image(a.image, load_model(a.weights), a.threshold)))
