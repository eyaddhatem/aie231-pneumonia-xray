"""Test-set evaluation and error analysis (spec 3.6).

Default use reproduces the final test table of the README from the frozen test probabilities
(`experiments/frozen_test_predictions.csv`, one column per seed), so the test images are not
predicted again (the test set is used once). Run from the repository root:

    python -m src.evaluate                       # README table, ROC, confusion matrix, error list
    python -m src.evaluate --threshold 0.5       # same at another threshold
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from .metrics import binary_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS = os.path.join(ROOT, "experiments")
FROZEN = os.path.join(EXPERIMENTS, "frozen_test_predictions.csv")
RECIPE = os.path.join(ROOT, "configs", "final_recipe.json")
REPORTED = ("accuracy", "recall_pneumonia", "recall_normal", "precision_pneumonia", "precision_normal",
            "f1_pneumonia", "f1_normal", "macro_f1", "auc", "tn", "fp", "fn", "tp")


def seed_columns(frozen: pd.DataFrame) -> list:
    """Probability columns of the frozen table: p42, p7, p123 -> [42, 7, 123]."""
    return [int(c[1:]) for c in frozen.columns if c.startswith("p") and c[1:].isdigit()]


def per_seed_table(y, probs: dict, thresholds) -> pd.DataFrame:
    """One row per (seed, threshold) with the full metric set of `binary_metrics`."""
    rows = []
    for seed, p in probs.items():
        for t in thresholds:
            m = binary_metrics(y, p, t)
            rows.append(dict(seed=seed, threshold=t, **{k: float(m[k]) for k in REPORTED}))
    return pd.DataFrame(rows)


def summary_table(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds, one row per threshold (spec 3.5: mean +- SD of 3 seeds)."""
    cols = ["recall_pneumonia", "recall_normal", "macro_f1", "auc", "accuracy", "fn", "fp"]
    g = per_seed.groupby("threshold")[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    return out[[c + s for c in cols for s in ("_mean", "_sd")]]


def ensemble_metrics(y, probs: dict, threshold: float) -> dict:
    """Metrics of the averaged probability of all seeds (a different predictor from the per-seed mean)."""
    return binary_metrics(y, np.mean(list(probs.values()), axis=0), threshold)


def error_table(frozen: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Misclassified test images of the seed ensemble, most confident mistakes first, with how many seeds got each wrong."""
    seeds = seed_columns(frozen)
    P = frozen[[f"p{s}" for s in seeds]].to_numpy()
    out = frozen.copy()
    out["p_mean"] = P.mean(1)
    out["pred"] = (out.p_mean >= threshold).astype(int)
    out["seeds_wrong"] = ((P >= threshold).astype(int) != out.label.to_numpy()[:, None]).sum(1)
    out["error"] = np.where(out.label == 1, "missed pneumonia (FN)", "false alarm (FP)")
    err = out[out.pred != out.label].copy()
    err["confidence_of_mistake"] = np.where(err.label == 1, 1 - err.p_mean, err.p_mean)
    return err.sort_values("confidence_of_mistake", ascending=False).reset_index(drop=True)


def plot_roc_and_confusion(y, probs: dict, threshold: float, path: str) -> str:
    """ROC curve of every seed and the mean confusion matrix at `threshold`, saved as one PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for s, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"seed {s} AUC={roc_auc_score(y, p):.3f}")
    ax[0].plot([0, 1], [0, 1], "k--")
    ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (test)")
    ax[0].legend()
    cm = np.mean([confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]) for p in probs.values()], axis=0)
    ax[1].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1.4)
    ax[1].set_xticks([0, 1], ["pred normal", "pred pneumonia"])
    ax[1].set_yticks([0, 1], ["true normal", "true pneumonia"])
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=15)
    ax[1].set_title(f"Confusion matrix, mean of {len(probs)} seeds, thr {threshold}")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def evaluate_frozen(frozen_csv: str = FROZEN, threshold: float = None, out_dir: str = EXPERIMENTS) -> dict:
    """Recompute every reported test number from the frozen probabilities and write them to `out_dir`."""
    if threshold is None:
        threshold = json.load(open(RECIPE))["threshold"]
    frozen = pd.read_csv(frozen_csv)
    y = frozen.label.to_numpy()
    probs = {s: frozen[f"p{s}"].to_numpy() for s in seed_columns(frozen)}
    per_seed = per_seed_table(y, probs, sorted({0.5, threshold}))
    summ = summary_table(per_seed)
    ens = ensemble_metrics(y, probs, threshold)
    err = error_table(frozen, threshold)
    os.makedirs(out_dir, exist_ok=True)
    per_seed.to_csv(os.path.join(out_dir, "test_results_per_seed.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "test_results_summary.csv"))
    err.to_csv(os.path.join(out_dir, "error_analysis.csv"), index=False)
    fig = plot_roc_and_confusion(y, probs, threshold, os.path.join(out_dir, "figures", "test_roc_confusion.png"))
    return dict(n=len(y), threshold=threshold, summary=summ, ensemble=ens, errors=err, figure=fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", default=FROZEN, help="CSV with label, subtype, file and one p<seed> column per model")
    ap.add_argument("--threshold", type=float, default=None, help="default: the threshold in configs/final_recipe.json")
    ap.add_argument("--out", default=EXPERIMENTS)
    a = ap.parse_args()
    r = evaluate_frozen(a.frozen, a.threshold, a.out)
    pd.set_option("display.width", 160)
    print(f"Test set: {r['n']} images. Mean +- SD over seeds (single models):")
    print(r["summary"].round(3).to_string())
    e = r["ensemble"]
    print(f"\nSeed ensemble at {r['threshold']}: recall pneumonia {e['recall_pneumonia']:.3f}, recall normal "
          f"{e['recall_normal']:.3f}, macro-F1 {e['macro_f1']:.3f}, AUC {e['auc']:.3f} (FN {e['fn']}, FP {e['fp']})")
    print(f"\n{len(r['errors'])} ensemble mistakes -> experiments/error_analysis.csv; figure -> {r['figure']}")
    print("Errors by kind:", r["errors"].groupby(["error", "subtype"]).size().to_dict())


if __name__ == "__main__":
    main()
