"""Tests for the training helpers, the frozen test evaluation (README numbers) and the bonus decision rule.

No dataset, no trained weights and no TFLite conversion (too slow for CI)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluate import FROZEN, error_table, evaluate_frozen
from src.optimize import pick


def test_gradient_tape_step_lowers_the_loss():
    import tensorflow as tf

    from src.models import build_cnn
    from src.train import gradient_tape_step
    tf.keras.utils.set_random_seed(0)
    m = build_cnn()
    opt = tf.keras.optimizers.Adam(1e-3)
    x = np.random.default_rng(0).random((8, 224, 224, 3)).astype("float32") * 255
    y = np.array([0, 1] * 4, dtype="float32")
    losses = [gradient_tape_step(m, opt, x, y, {0: 2.0, 1: 0.67}) for _ in range(25)]
    assert losses[-1] < losses[0]


def test_train_pipeline_batches_and_augments(tmp_path):
    from src.train import train_pipeline
    paths = []
    for i in range(5):
        p = tmp_path / f"x{i}.jpeg"
        Image.fromarray((np.random.default_rng(i).random((240, 300)) * 255).astype("uint8")).save(p)
        paths.append(str(p))
    x, y = next(iter(train_pipeline(pd.DataFrame({"path": paths, "label": [0, 1, 1, 0, 1]}), batch_size=4)))
    assert tuple(x.shape) == (4, 224, 224, 3) and tuple(y.shape) == (4,)


def test_frozen_evaluation_reproduces_the_readme_table(tmp_path):
    r = evaluate_frozen(FROZEN, 0.15, str(tmp_path))
    s = r["summary"].loc[0.15]
    assert r["n"] == 923
    assert round(s.recall_pneumonia_mean, 3) == 0.968 and round(s.recall_pneumonia_sd, 3) == 0.018
    assert round(s.recall_normal_mean, 3) == 0.923 and round(s.macro_f1_mean, 3) == 0.943
    assert round(r["summary"].loc[0.5].recall_pneumonia_mean, 3) == 0.920
    assert round(r["ensemble"]["recall_pneumonia"], 3) == 0.977 and round(r["ensemble"]["auc"], 3) == 0.990


def test_error_table_lists_only_mistakes_most_confident_first():
    err = error_table(pd.read_csv(FROZEN), 0.15)
    assert len(err) == 36 and (err.pred != err.label).all()
    assert err.confidence_of_mistake.is_monotonic_decreasing


@pytest.mark.parametrize("same,recall,expected", [(99.5, 0.950, "TFLite b"),     # smallest variant passes
                                                  (98.0, 0.950, "TFLite a"),     # b changes too many decisions
                                                  (99.5, 0.940, "TFLite a")])    # b loses too much recall
def test_optimization_decision_rule(same, recall, expected):
    t = pd.DataFrame([dict(variant="Keras", size_mb=58.9, same_decision_pct=100.0, recall_pneumonia=0.950),
                      dict(variant="TFLite a", size_mb=29.4, same_decision_pct=100.0, recall_pneumonia=0.950),
                      dict(variant="TFLite b", size_mb=14.8, same_decision_pct=same, recall_pneumonia=recall)])
    assert pick(t).variant == expected


def test_optimization_decision_rule_can_reject_everything():
    t = pd.DataFrame([dict(variant="Keras", size_mb=58.9, same_decision_pct=100.0, recall_pneumonia=0.95),
                      dict(variant="TFLite a", size_mb=14.8, same_decision_pct=90.0, recall_pneumonia=0.80)])
    assert pick(t) is None
