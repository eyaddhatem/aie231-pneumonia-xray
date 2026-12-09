"""The saved result tables in experiments/ must reproduce the numbers quoted in the report."""
import numpy as np
import pandas as pd

from src.metrics import binary_metrics

F = pd.read_csv("experiments/frozen_m7_test_probabilities.csv")
SEEDS = (42, 7, 123)


def test_frozen_test_set_shape():
    assert len(F) == 923 and int(F.label.sum()) == 688 and int((1 - F.label).sum()) == 235 and F.file.is_unique


def test_final_numbers_at_fixed_threshold():
    ms = [binary_metrics(F.label, F["p%d" % s], 0.15) for s in SEEDS]
    assert abs(np.mean([m["recall_pneumonia"] for m in ms]) - 0.968) < 0.001
    assert abs(np.mean([m["recall_normal"] for m in ms]) - 0.923) < 0.001
    assert abs(np.mean([m["fn"] for m in ms]) - 22.3) < 0.1 and abs(np.mean([m["fp"] for m in ms]) - 18.0) < 0.1
    ens = binary_metrics(F.label, F[["p%d" % s for s in SEEDS]].mean(axis=1), 0.15)
    assert (ens["fn"], ens["fp"]) == (16, 20)


def test_ablation_table_has_six_settings_two_seeds():
    a = pd.read_csv("experiments/ablations_val_saved.csv")
    assert a.ablation.nunique() == 6 and (a.groupby("ablation").seed.nunique() == 2).all()
