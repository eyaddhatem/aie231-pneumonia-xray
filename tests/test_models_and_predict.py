"""Regression tests for the parameter counts, the fine-tuning bug (M4 problem 2), Dropout at inference
(M4 problem 3) and the inference entry point. No ImageNet download: pretrained=False."""
import numpy as np
from PIL import Image

from src.models import assert_deterministic, build_cnn, build_vgg, layer_table, n_trainable, unfreeze_last_block
from src.predict import load_model, predict


def test_small_cnn_hand_count():
    m = build_cnn()
    assert m.count_params() == 27809
    layer_table(m)                                  # asserts every layer matches the hand formula


def test_vgg16_counts_and_block5_unfreezing():
    m, base = build_vgg(0.5, pretrained=False)
    assert m.count_params() == 14715201
    unfreeze_last_block(m, base)                    # asserts exactly 7,079,937 trainable weights
    assert n_trainable(m) == 7079937


def test_inference_is_deterministic_and_entry_point_works(tmp_path):
    m, _ = build_vgg(0.5, pretrained=False)
    assert_deterministic(m)
    w = str(tmp_path / "w.weights.h5"); m.save_weights(w)
    img = tmp_path / "x.jpeg"
    Image.fromarray((np.random.default_rng(1).random((256, 256)) * 255).astype("uint8")).save(img)
    r = predict(img, load_model(w))
    assert 0.0 <= r["p_pneumonia"] <= 1.0 and r["label"] in ("NORMAL", "PNEUMONIA") and r["threshold"] == 0.15