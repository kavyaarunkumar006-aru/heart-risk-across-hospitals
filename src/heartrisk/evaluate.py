"""Metrics, bootstrap confidence intervals and the cross-hospital evaluation designs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from heartrisk.data import FEATURES

SEED = 42


def metrics_at(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Discrimination, calibration and error rates for predicted probabilities `p`."""
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    both_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "auc": float(roc_auc_score(y, p)) if both_classes else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": (tp + tn) / len(y),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "missed": fn,
        "false_alarms": fp,
    }


def bootstrap_ci(y, p, metric: str = "auc", n_boot: int = 1000, threshold: float = 0.5,
                 seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap interval for "auc", "recall", "specificity" or "accuracy"."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    yb, pb = y[idx], p[idx]
    if metric == "auc":
        values = [roc_auc_score(a, b) for a, b in zip(yb, pb) if 0 < a.sum() < len(a)]
    else:
        pred = pb >= threshold
        tp = (pred & (yb == 1)).sum(1)
        tn = (~pred & (yb == 0)).sum(1)
        pos, neg = (yb == 1).sum(1), (yb == 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            values = {"recall": tp / pos, "specificity": tn / neg, "accuracy": (tp + tn) / len(y)}[metric]
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def internal_cv_predictions(model, df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold probabilities from stratified cross-validation inside one dataset."""
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    return cross_val_predict(clone(model), df[FEATURES], df["target"], cv=cv, method="predict_proba")[:, 1]


def train_predict(model, train: pd.DataFrame, test: pd.DataFrame):
    """Fit a fresh copy on `train`, return (fitted model, probabilities on `test`)."""
    fitted = clone(model).fit(train[FEATURES], train["target"])
    return fitted, fitted.predict_proba(test[FEATURES])[:, 1]


def threshold_for_recall(y, p, target_recall: float) -> float:
    """Highest threshold whose recall on (y, p) is at least `target_recall`."""
    y, p = np.asarray(y), np.asarray(p)
    for t in np.sort(np.unique(np.round(p, 4)))[::-1]:
        if metrics_at(y, p, t)["recall"] >= target_recall:
            return float(t)
    return 0.0


def recalibrate_intercept(p: np.ndarray, target_prevalence: float) -> np.ndarray:
    """Shift predictions on the logit scale so their mean matches a new hospital's disease rate.

    This is "recalibration in the large": it changes no ranking (AUC stays the same), only
    the level of the probabilities. In practice the new hospital's rate would come from a small
    local audit; here we use it to show how much of the error is a simple base-rate shift.
    """
    eps = 1e-6
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    logit = np.log(p / (1 - p))
    lo, hi = -10.0, 10.0
    for _ in range(100):  # bisection on the shift
        mid = (lo + hi) / 2
        mean = (1 / (1 + np.exp(-(logit + mid)))).mean()
        lo, hi = (mid, hi) if mean < target_prevalence else (lo, mid)
    return 1 / (1 + np.exp(-(logit + (lo + hi) / 2)))


def calibration_table(y, p, bins: int = 5) -> pd.DataFrame:
    """Mean predicted vs observed rate in quantile bins of predicted risk."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    return frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
