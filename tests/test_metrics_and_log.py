"""Unit tests for the metric function and the experiment log."""
from src.explog import LOG_COLUMNS, log_run
from src.metrics import binary_metrics


def test_binary_metrics_hand_example():
    m = binary_metrics([0, 0, 1, 1, 1, 1], [0.1, 0.6, 0.9, 0.4, 0.2, 0.8])     # decisions at 0.5: 0 1 1 0 0 1
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 2, 2)
    assert abs(m["recall_pneumonia"] - 0.5) < 1e-9 and abs(m["recall_normal"] - 0.5) < 1e-9
    assert abs(m["auc"] - 0.75) < 1e-9


def test_threshold_moves_the_decision():
    assert binary_metrics([1, 1], [0.2, 0.3], threshold=0.15)["recall_pneumonia"] == 1.0
    assert binary_metrics([1, 1], [0.2, 0.3], threshold=0.5)["recall_pneumonia"] == 0.0


def test_log_run_appends_rows_with_increasing_ids(tmp_path):
    p = str(tmp_path / "log.csv")
    assert log_run(p, "t", "m", {}, 1, 0.0, 1, "val", {}) == "R001"
    assert log_run(p, "t", "m", {}, 1, 0.0, 1, "val", {"auc": 0.9}) == "R002"
    header = open(p).readline().strip().split(",")
    assert header == LOG_COLUMNS