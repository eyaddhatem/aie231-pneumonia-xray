"""Unit tests for data cleaning, leak-free splitting and the tf.data pipeline (no dataset needed)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data import IMG_SIZE, check_no_leakage, class_weights, drop_exact_duplicates, make_dataset, make_splits, normal_case_id


def test_drop_exact_duplicates_keeps_one_copy_and_drops_conflicts():
    d = pd.DataFrame({"md5": ["a", "a", "b", "b", "c"], "label": [0, 0, 0, 1, 1]})
    assert sorted(drop_exact_duplicates(d).md5) == ["a", "c"]


def test_class_weights_balanced_formula():
    assert class_weights(pd.DataFrame({"label": [0, 1, 1, 1]})) == {0: 2.0, 1: 4 / 6}


def test_check_no_leakage_catches_a_patient_in_two_splits():
    ok = pd.DataFrame({"group": ["g1", "g2", "g3"], "md5": ["x", "y", "z"], "path": ["1", "2", "3"], "split": ["train", "val", "test"]})
    check_no_leakage(ok)
    bad = ok.copy(); bad.loc[2, "group"] = "g1"
    with pytest.raises(AssertionError):
        check_no_leakage(bad)


def test_make_splits_is_grouped_and_about_70_15_15():
    n = 400
    d = pd.DataFrame({"path": [f"p{i}" for i in range(n)], "md5": [f"h{i}" for i in range(n)],
                      "label": [1] * 300 + [0] * 100, "patient_id": [f"person{i // 3}" for i in range(300)] + [None] * 100})
    s = make_splits(d)
    check_no_leakage(s)
    share = s.split.value_counts(normalize=True)
    assert 0.6 < share["train"] < 0.8 and 0.08 < share["val"] < 0.22 and 0.08 < share["test"] < 0.22


def test_normal_case_id():
    assert normal_case_id("IM-0523-0001-0002.jpeg") == "IM-0523"
    assert normal_case_id("NORMAL2-IM-0523-0001.jpeg") == "N2-0523"
    assert normal_case_id("person12_virus_3.jpeg") is None


def test_make_dataset_shape_range_and_grey_to_rgb(tmp_path):
    p = tmp_path / "x.jpeg"
    Image.fromarray((np.random.default_rng(0).random((300, 420)) * 255).astype("uint8"), "L").save(p)
    x, y = next(iter(make_dataset(pd.DataFrame({"path": [str(p)], "label": [1]}), batch_size=1)))
    assert tuple(x.shape) == (1, IMG_SIZE, IMG_SIZE, 3) and x.dtype.name == "float32"
    assert 0.0 <= float(x.numpy().min()) and float(x.numpy().max()) <= 255.0 and float(y[0]) == 1.0