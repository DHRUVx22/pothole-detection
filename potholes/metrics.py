"""Metrics, including one that recognising the drive cannot improve."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(x, dtype=np.float64)))


def within_drive_auc(label: np.ndarray, score: np.ndarray, drive: np.ndarray) -> float:
    """AUC over positive/negative pairs taken from the same drive only.

    Knowing which drive a frame came from gives no advantage here: a score that
    depends only on the drive gets exactly 0.5.
    """
    wins = pairs = 0.0
    for d in np.unique(drive):
        m = drive == d
        n_pos = int(label[m].sum())
        n_neg = int(m.sum()) - n_pos
        if n_pos and n_neg:
            pairs += n_pos * n_neg
            wins += roc_auc_score(label[m], score[m]) * n_pos * n_neg
    return wins / pairs if pairs else float("nan")


def fit_temperature(logit: np.ndarray, label: np.ndarray) -> float:
    """Single-parameter calibration fitted by minimising log loss."""

    def nll(log_t: float) -> float:
        z = logit / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - label * z))

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def best_f1_threshold(label: np.ndarray, prob: np.ndarray) -> float:
    candidates = np.unique(prob)
    mids = (candidates[1:] + candidates[:-1]) / 2
    f1 = [precision_recall_fscore_support(label, prob >= t, average="binary", zero_division=0)[2] for t in mids]
    return float(mids[int(np.argmax(f1))])


def expected_calibration_error(label: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    index = np.minimum((prob * bins).astype(int), bins - 1)
    return float(sum(abs(label[index == b].mean() - prob[index == b].mean()) * np.mean(index == b) for b in np.unique(index)))


def ranking(label: np.ndarray, score: np.ndarray, drive: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(label, score)),
        "average_precision": float(average_precision_score(label, score)),
        "within_drive_auc": float(within_drive_auc(label, score, drive)),
    }


def classification(label: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(label, pred, average="binary", zero_division=0)
    return {
        "accuracy": float(np.mean(pred == label)),
        "balanced_accuracy": float(balanced_accuracy_score(label, pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(label, pred, labels=[0, 1]).tolist(),
    }


def group_bootstrap(fn, groups: np.ndarray, n: int = 1000, seed: int = 0) -> list[float]:
    """95% interval for fn(index), resampling whole scenes, not single frames."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(n):
        chosen = rng.integers(len(members), size=len(members))
        try:
            values.append(fn(np.concatenate([members[i] for i in chosen])))
        except ValueError:  # a resample with a single class
            continue
    return [float(v) for v in np.nanpercentile(values, [2.5, 97.5])]
