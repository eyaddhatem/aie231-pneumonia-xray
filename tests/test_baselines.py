"""Baselines (spec 3.3): hand parameter count of the MLP and leak-free fitting on a tiny synthetic problem."""
import numpy as np

from src.baselines import build_mlp, fit_baselines, score


def test_mlp_baseline_hand_count():
    assert build_mlp(4096).count_params() == 4096 * 64 + 64 + 64 + 1 == 262273


def test_baselines_fit_and_majority_is_trivial():
    rng = np.random.default_rng(0)
    Xtr, Xva = rng.random((60, 16)), rng.random((20, 16))
    ytr, yva = np.r_[np.ones(45), np.zeros(15)].astype(int), np.r_[np.ones(15), np.zeros(5)].astype(int)
    Xtr[ytr == 1] += 0.8                                 # separable signal so the learned baselines beat chance
    Xva[yva == 1] += 0.8
    s = score(fit_baselines(Xtr, ytr, Xva, yva), Xva, yva)
    assert s.loc["majority", "recall_pneumonia"] == 1.0 and s.loc["majority", "recall_normal"] == 0.0
    assert s.loc["logreg", "auc"] > 0.9 and s.loc["mlp_1hidden", "auc"] > 0.9
