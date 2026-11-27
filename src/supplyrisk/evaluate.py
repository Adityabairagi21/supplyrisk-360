"""Metrics, validation-based threshold selection, bootstrap CIs and curve tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config

METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier")


def choose_threshold(y_val, p_val) -> float:
    """Threshold maximising Youden's J = TPR - FPR on the validation set (never on test).

    F1-maximisation was rejected: when the positive class is the majority (Global 61%,
    DataCo 57%) the F1-optimal rule degenerates to "flag everything" (recall 100%), which
    is useless operationally. Youden's J weighs both classes equally.
    """
    if len(np.unique(y_val)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_val, p_val)
    j = tpr - fpr
    thr = np.clip(thr, 0, 1)
    return float(thr[int(np.argmax(j))])


def metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y)
    p = np.asarray(p)
    yhat = (p >= threshold).astype(int)
    two_classes = len(np.unique(y)) == 2
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if two_classes else np.nan,
        "pr_auc": average_precision_score(y, p) if two_classes else np.nan,
        "brier": brier_score_loss(y, p),
        "threshold": threshold,
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
    }


def majority_baseline(y_train, y_test) -> dict:
    """Constant predictor at the training base rate: the floor every model must beat."""
    rate = float(np.mean(y_train))
    p = np.full(len(y_test), rate)
    m = metrics(y_test, p, threshold=0.5)
    m["roc_auc"], m["pr_auc"] = 0.5, float(np.mean(y_test))
    return m


def bootstrap_ci(y, p, *, n_boot=500, seed=config.SEED, alpha=0.05) -> dict:
    """Percentile bootstrap CIs for ROC-AUC and PR-AUC on the test set."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    roc, pr = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        roc.append(roc_auc_score(y[idx], p[idx]))
        pr.append(average_precision_score(y[idx], p[idx]))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"roc_auc_lo": np.percentile(roc, lo), "roc_auc_hi": np.percentile(roc, hi),
            "pr_auc_lo": np.percentile(pr, lo), "pr_auc_hi": np.percentile(pr, hi)}


def curve_tables(y, p, label: str):
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    roc = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    pr = pd.DataFrame({"recall": rec, "precision": prec})
    # thin long curves for Power BI (keeps shape, <= ~400 points)
    for df in (roc, pr):
        if len(df) > 400:
            df.drop(df.index[~np.isin(np.arange(len(df)), np.linspace(0, len(df) - 1, 400).astype(int))],
                    inplace=True)
    roc["model"] = pr["model"] = label
    return roc.reset_index(drop=True), pr.reset_index(drop=True)


def calibration_table(y, p, label: str, bins=10) -> pd.DataFrame:
    frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean, "observed_rate": frac, "model": label})


def confusion(y, p, threshold) -> pd.DataFrame:
    tn, fp, fn, tp = confusion_matrix(y, (np.asarray(p) >= threshold).astype(int), labels=[0, 1]).ravel()
    return pd.DataFrame({"actual": ["No disruption", "No disruption", "Disruption", "Disruption"],
                         "predicted": ["No disruption", "Disruption", "No disruption", "Disruption"],
                         "count": [tn, fp, fn, tp]})


def risk_tier(p) -> np.ndarray:
    p = np.asarray(p)
    out = np.empty(len(p), dtype=object)
    for name, (lo, hi) in config.RISK_TIERS.items():
        out[(p >= lo) & (p < hi)] = name
    return out
