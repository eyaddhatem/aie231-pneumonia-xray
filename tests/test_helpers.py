"""Fast checks (no dataset, no GPU, no downloads): run with `python -m pytest -q` from the repository root."""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.data import case_leak_report, check_no_leakage, class_weights, drop_exact_duplicates, normal_case_id
from src.metrics import binary_metrics
from src.tracking import log_run


def test_metrics_known_case():
    m = binary_metrics([0, 0, 1, 1, 1, 1], [0.1, 0.6, 0.9, 0.4, 0.2, 0.8])      # predictions at 0.5: 0 1 1 0 0 1
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 2, 2)
    assert abs(m["recall_pneumonia"] - 0.5) < 1e-9 and abs(m["recall_normal"] - 0.5) < 1e-9 and abs(m["auc"] - 0.75) < 1e-9


def test_class_weights_formula():
    assert class_weights(pd.DataFrame({"label": [0, 1, 1, 1]})) == {0: 2.0, 1: 4 / 6}        # w_c = N / (2 n_c)


def test_duplicates_and_conflicting_labels():
    d = pd.DataFrame({"md5": ["a", "a", "b", "b", "c"], "label": [0, 0, 0, 1, 1]})
    assert sorted(drop_exact_duplicates(d).md5) == ["a", "c"]


def test_leakage_check_catches_shared_patient():
    ok = pd.DataFrame({"group": ["g1", "g2", "g3"], "md5": ["x", "y", "z"], "path": ["1", "2", "3"], "split": ["train", "val", "test"]})
    check_no_leakage(ok)
    bad = ok.copy(); bad.loc[2, "group"] = "g1"
    with pytest.raises(AssertionError):
        check_no_leakage(bad)


def test_normal_case_key_and_leak_report():
    assert normal_case_id("IM-0523-0001-0002.jpeg") == "IM-0523" and normal_case_id("NORMAL2-IM-0523-0001.jpeg") == "N2-0523"
    assert normal_case_id("person12_virus_3.jpeg") is None
    d = pd.DataFrame({"label": [0, 0, 0], "split": ["train", "test", "val"], "path": ["IM-0001-0001.jpeg", "IM-0001-0002.jpeg", "IM-0002-0001.jpeg"]})
    assert case_leak_report(d)["cases_in_several_splits"] == 1


def test_log_run_ids_increase():
    p = os.path.join(tempfile.mkdtemp(), "log.csv")
    assert log_run(p, "t", "m", {}, 1, 0.0, 1, "val", {}) == "R001" and log_run(p, "t", "m", {}, 1, 0.0, 1, "val", {}) == "R002"


tf = pytest.importorskip("tensorflow")


def test_hand_parameter_counts_match_keras():
    from src.models import build_cnn, build_vgg, layer_table, n_trainable, unfreeze_last_block
    assert layer_table(build_cnn()).params.sum() == 27809                       # asserts every layer against the hand formula
    assert layer_table(build_cnn(8)).params.sum() == 8209 and layer_table(build_cnn(32)).params.sum() == 101569
    model, base = build_vgg(0.5, pretrained=False)
    assert model.count_params() == 14715201
    unfreeze_last_block(model, base)                                            # asserts 7,079,937 trainable inside
    assert n_trainable(model) == 7079937


def test_inference_is_deterministic():
    from src.models import assert_deterministic, build_vgg
    assert_deterministic(build_vgg(0.5, pretrained=False)[0])                   # Dropout must be off at prediction time


def test_predict_image_roundtrip(tmp_path):
    from PIL import Image
    from src.models import build_vgg
    from src.predict import load_model, predict_image
    model, _ = build_vgg(0.5, pretrained=False)
    w = str(tmp_path / "w.weights.h5"); model.save_weights(w)
    img = str(tmp_path / "x.jpeg"); Image.fromarray((np.random.default_rng(0).random((90, 70)) * 255).astype("uint8")).save(img)
    out = predict_image(img, load_model(w))
    assert out["decision"] in ("NORMAL", "PNEUMONIA") and 0 <= out["p_pneumonia"] <= 1
    assert out == predict_image(img, load_model(w))                              # same input, same output
